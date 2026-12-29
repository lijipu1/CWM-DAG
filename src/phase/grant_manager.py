from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from src.phase.icv_request import ICVRequest


GRANT_ACTIVE = "ACTIVE"
GRANT_EXPIRED = "EXPIRED"
GRANT_CONSUMED = "CONSUMED"
GRANT_REVOKED = "REVOKED"


@dataclass
class Grant:
    grant_id: str
    vehicle_id: str
    movement_id: str
    phase_id: str
    issued_time: float
    valid_from: float
    valid_until: float
    grant_status: str = GRANT_ACTIVE
    revoke_reason: str | None = None
    consumed_time: float | None = None
    reserved_entry_time: float | None = None
    reserved_exit_time: float | None = None
    reserved_lane_id: str | None = None
    original_reserved_entry_time: float | None = None
    original_reserved_exit_time: float | None = None
    retime_count: int = 0
    delay_retime_count: int = 0
    advance_retime_count: int = 0
    last_retime_time: float | None = None
    predicted_entry_speed_mps: float | None = None
    predicted_entry_delay_seconds: float = 0.0
    conflict_profile_speed_cap_mps: float | None = None
    conflict_profile_control_distance_m: float = 0.0
    conflict_profile_predecessor_ids: tuple[str, ...] = ()
    conflict_profile_minimum_pet_seconds: float | None = None

    def __post_init__(self) -> None:
        if not self.grant_id or not self.vehicle_id or not self.movement_id or not self.phase_id:
            raise ValueError("Grant identifiers must be non-empty.")
        if self.valid_until < self.valid_from:
            raise ValueError("Grant valid_until must be greater than or equal to valid_from.")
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
        ):
            raise ValueError("Conflict-profile metadata requires a speed cap")

    def valid_at(self, simulation_time: float) -> bool:
        return self.grant_status == GRANT_ACTIVE and self.valid_from <= simulation_time <= self.valid_until

    def to_dict(self) -> dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "vehicle_id": self.vehicle_id,
            "movement_id": self.movement_id,
            "phase_id": self.phase_id,
            "issued_time": self.issued_time,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "grant_status": self.grant_status,
            "revoke_reason": self.revoke_reason,
            "consumed_time": self.consumed_time,
            "reserved_entry_time": self.reserved_entry_time,
            "reserved_exit_time": self.reserved_exit_time,
            "reserved_lane_id": self.reserved_lane_id,
            "original_reserved_entry_time": self.original_reserved_entry_time,
            "original_reserved_exit_time": self.original_reserved_exit_time,
            "retime_count": self.retime_count,
            "delay_retime_count": self.delay_retime_count,
            "advance_retime_count": self.advance_retime_count,
            "last_retime_time": self.last_retime_time,
            "predicted_entry_speed_mps": self.predicted_entry_speed_mps,
            "predicted_entry_delay_seconds": self.predicted_entry_delay_seconds,
            "conflict_profile_speed_cap_mps": self.conflict_profile_speed_cap_mps,
            "conflict_profile_control_distance_m": (
                self.conflict_profile_control_distance_m
            ),
            "conflict_profile_predecessor_ids": list(
                self.conflict_profile_predecessor_ids
            ),
            "conflict_profile_minimum_pet_seconds": (
                self.conflict_profile_minimum_pet_seconds
            ),
        }


@dataclass
class GrantManager:
    validity_seconds: float = 6.0
    max_per_movement: int = 1
    grants: dict[str, Grant] = field(default_factory=dict)
    counter: int = 0

    def reset(self) -> None:
        self.grants.clear()
        self.counter = 0

    def expire(self, simulation_time: float) -> None:
        for grant in self.grants.values():
            if grant.grant_status == GRANT_ACTIVE and simulation_time > grant.valid_until:
                grant.grant_status = GRANT_EXPIRED
                grant.revoke_reason = "expired"

    def issue_for_phase(
        self,
        *,
        phase: dict[str, Any],
        requests: list[ICVRequest],
        vehicle_types: dict[str, str],
        simulation_time: float,
    ) -> list[Grant]:
        self.expire(simulation_time)
        if phase["phase_id"] == "phase_clearance":
            return []
        movement_ids = set(phase["movement_ids"])
        grants: list[Grant] = []
        for movement_id in sorted(movement_ids, key=_movement_key):
            active_for_movement = sum(
                grant.movement_id == movement_id and grant.valid_at(simulation_time)
                for grant in self.grants.values()
            )
            available_slots = max(0, self.max_per_movement - active_for_movement)
            if available_slots == 0:
                continue
            eligible = [
                request
                for request in requests
                if request.movement_id == movement_id
                and vehicle_types.get(request.vehicle_id) == "ICV"
                and request.downstream_available
                and not request.inside_conflict_zone
                and not self.g_i(request.vehicle_id, simulation_time)
                and not self._already_consumed(request.vehicle_id)
            ]
            eligible = _lane_interleaved_queue(eligible)
            for request in eligible[:available_slots]:
                grant = self._new_grant(
                    request=request,
                    phase_id=phase["phase_id"],
                    simulation_time=simulation_time,
                )
                self.grants[grant.grant_id] = grant
                grants.append(grant)
        return grants

    def issue_for_reservations(
        self,
        *,
        reservations: list[Any],
        requests: list[ICVRequest],
        vehicle_types: dict[str, str],
        simulation_time: float,
        validity_grace_seconds: float,
    ) -> list[Grant]:
        self.expire(simulation_time)
        requests_by_id = {request.vehicle_id: request for request in requests}
        grants: list[Grant] = []
        for reservation in reservations:
            request = requests_by_id.get(str(reservation.vehicle_id))
            if request is None or vehicle_types.get(request.vehicle_id) != "ICV":
                continue
            if self.g_i(request.vehicle_id, simulation_time) or self._already_consumed(
                request.vehicle_id
            ):
                continue
            active_for_movement = sum(
                grant.movement_id == request.movement_id
                and grant.valid_at(simulation_time)
                for grant in self.grants.values()
            )
            if active_for_movement >= self.max_per_movement:
                continue
            grant = self._new_grant(
                request=request,
                phase_id="reservation_timeline",
                simulation_time=simulation_time,
                valid_until=float(reservation.exit_time) + float(validity_grace_seconds),
                reserved_entry_time=float(reservation.entry_time),
                reserved_exit_time=float(reservation.exit_time),
                reserved_lane_id=request.lane_id,
                predicted_entry_speed_mps=getattr(
                    reservation, "predicted_entry_speed_mps", None
                ),
                predicted_entry_delay_seconds=float(
                    getattr(reservation, "predicted_entry_delay_seconds", 0.0)
                ),
                conflict_profile_speed_cap_mps=getattr(
                    reservation, "conflict_profile_speed_cap_mps", None
                ),
                conflict_profile_control_distance_m=float(
                    getattr(reservation, "conflict_profile_control_distance_m", 0.0)
                ),
                conflict_profile_predecessor_ids=tuple(
                    getattr(reservation, "conflict_profile_predecessor_ids", ())
                ),
                conflict_profile_minimum_pet_seconds=getattr(
                    reservation, "conflict_profile_minimum_pet_seconds", None
                ),
            )
            self.grants[grant.grant_id] = grant
            grants.append(grant)
        return grants

    def g_i(self, vehicle_id: str, simulation_time: float) -> int:
        return int(any(grant.vehicle_id == vehicle_id and grant.valid_at(simulation_time) for grant in self.grants.values()))

    def active_grant_for(self, vehicle_id: str, simulation_time: float) -> Grant | None:
        for grant in self.grants.values():
            if grant.vehicle_id == vehicle_id and grant.valid_at(simulation_time):
                return grant
        return None

    def consume(self, vehicle_id: str, simulation_time: float) -> None:
        grant = self.active_grant_for(vehicle_id, simulation_time)
        if grant is not None:
            grant.grant_status = GRANT_CONSUMED
            grant.consumed_time = simulation_time

    def revoke(self, vehicle_id: str, reason: str) -> None:
        for grant in self.grants.values():
            if grant.vehicle_id == vehicle_id and grant.grant_status == GRANT_ACTIVE:
                grant.grant_status = GRANT_REVOKED
                grant.revoke_reason = reason

    def _already_consumed(self, vehicle_id: str) -> bool:
        return any(
            grant.vehicle_id == vehicle_id and grant.grant_status == GRANT_CONSUMED
            for grant in self.grants.values()
        )

    def _new_grant(
        self,
        *,
        request: ICVRequest,
        phase_id: str,
        simulation_time: float,
        valid_until: float | None = None,
        reserved_entry_time: float | None = None,
        reserved_exit_time: float | None = None,
        reserved_lane_id: str | None = None,
        predicted_entry_speed_mps: float | None = None,
        predicted_entry_delay_seconds: float = 0.0,
        conflict_profile_speed_cap_mps: float | None = None,
        conflict_profile_control_distance_m: float = 0.0,
        conflict_profile_predecessor_ids: tuple[str, ...] = (),
        conflict_profile_minimum_pet_seconds: float | None = None,
    ) -> Grant:
        self.counter += 1
        return Grant(
            grant_id=f"grant_{self.counter:06d}",
            vehicle_id=request.vehicle_id,
            movement_id=request.movement_id,
            phase_id=phase_id,
            issued_time=simulation_time,
            valid_from=simulation_time,
            valid_until=(
                simulation_time + self.validity_seconds
                if valid_until is None
                else float(valid_until)
            ),
            reserved_entry_time=reserved_entry_time,
            reserved_exit_time=reserved_exit_time,
            reserved_lane_id=reserved_lane_id,
            original_reserved_entry_time=reserved_entry_time,
            original_reserved_exit_time=reserved_exit_time,
            predicted_entry_speed_mps=predicted_entry_speed_mps,
            predicted_entry_delay_seconds=predicted_entry_delay_seconds,
            conflict_profile_speed_cap_mps=conflict_profile_speed_cap_mps,
            conflict_profile_control_distance_m=conflict_profile_control_distance_m,
            conflict_profile_predecessor_ids=conflict_profile_predecessor_ids,
            conflict_profile_minimum_pet_seconds=(
                conflict_profile_minimum_pet_seconds
            ),
        )


def _movement_key(movement_id: str) -> int:
    order = {
        "E_L": 0,
        "E_S": 1,
        "E_R": 2,
        "S_L": 3,
        "S_S": 4,
        "S_R": 5,
        "W_L": 6,
        "W_S": 7,
        "W_R": 8,
        "N_L": 9,
        "N_S": 10,
        "N_R": 11,
    }
    return order.get(movement_id, 999)


def _lane_interleaved_queue(requests: list[ICVRequest]) -> list[ICVRequest]:
    by_lane: dict[str, list[ICVRequest]] = {}
    for request in requests:
        by_lane.setdefault(request.lane_id, []).append(request)
    for queue in by_lane.values():
        queue.sort(
            key=lambda request: (
                request.distance_to_stop_line,
                request.request_time,
                request.vehicle_id,
            )
        )
    ordered: list[ICVRequest] = []
    while any(by_lane.values()):
        active_lanes = sorted(
            (lane_id for lane_id, queue in by_lane.items() if queue),
            key=lambda lane_id: (
                by_lane[lane_id][0].distance_to_stop_line,
                by_lane[lane_id][0].request_time,
                lane_id,
            ),
        )
        for lane_id in active_lanes:
            ordered.append(by_lane[lane_id].pop(0))
    return ordered
