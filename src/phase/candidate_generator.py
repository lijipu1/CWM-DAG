from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.phase.icv_request import ICVRequest


@dataclass(frozen=True)
class CandidatePhase:
    phase_id: str
    movement_ids: tuple[str, ...]
    requested_vehicle_ids: tuple[str, ...]
    rejected_vehicle_ids: tuple[str, ...]
    rejection_reasons: dict[str, str]
    related_hdv_ids: tuple[str, ...]
    occupied_conflict_zones: tuple[str, ...]
    downstream_status: dict[str, bool]
    feasible: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_id": self.phase_id,
            "movement_ids": list(self.movement_ids),
            "requested_vehicle_ids": list(self.requested_vehicle_ids),
            "rejected_vehicle_ids": list(self.rejected_vehicle_ids),
            "rejection_reasons": self.rejection_reasons,
            "related_hdv_ids": list(self.related_hdv_ids),
            "occupied_conflict_zones": list(self.occupied_conflict_zones),
            "downstream_status": self.downstream_status,
            "feasible": self.feasible,
        }


class CandidateGenerator:
    def __init__(
        self,
        conflict_matrix: dict[str, Any],
        *,
        allow_clearance: bool = True,
        block_hdv_immediate_conflicts: bool = True,
        block_hdv_inside_conflicts: bool = True,
    ):
        self.conflict_matrix = conflict_matrix
        self.allow_clearance = allow_clearance
        self.block_hdv_immediate_conflicts = block_hdv_immediate_conflicts
        self.block_hdv_inside_conflicts = block_hdv_inside_conflicts

    def generate(
        self,
        *,
        requests: list[ICVRequest],
        phase_library: dict[str, Any],
        hdv_states: list[Any] | None = None,
        occupied_movements: set[str] | None = None,
        current_phase_id: str | None = None,
        current_phase_age: float = 0.0,
        minimum_hold_time: float = 0.0,
        clearance_required: bool = False,
    ) -> list[CandidatePhase]:
        hdv_states = hdv_states or []
        occupied_movements = occupied_movements or set()
        active_requests = [request for request in requests if not request.inside_conflict_zone]
        request_movements = {request.movement_id for request in active_requests}
        candidates: list[CandidatePhase] = []
        if self.allow_clearance:
            candidates.append(
                CandidatePhase(
                    phase_id="phase_clearance",
                    movement_ids=(),
                    requested_vehicle_ids=(),
                    rejected_vehicle_ids=tuple(request.vehicle_id for request in active_requests),
                    rejection_reasons={request.vehicle_id: "clearance_phase" for request in active_requests},
                    related_hdv_ids=(),
                    occupied_conflict_zones=(),
                    downstream_status={},
                    feasible=True,
                )
            )
        for phase in phase_library["phases"]:
            phase_id = phase["phase_id"]
            movements = tuple(phase["movement_ids"])
            if not movements:
                continue
            served_requests = [request for request in active_requests if request.movement_id in movements]
            if not served_requests:
                continue
            requested_vehicle_ids = tuple(request.vehicle_id for request in served_requests)
            downstream_status = {request.vehicle_id: request.downstream_available for request in served_requests}
            rejection_reasons: dict[str, str] = {}
            related_hdv_ids: set[str] = set()
            occupied_zones: set[str] = set()
            feasible = True
            if clearance_required:
                feasible = False
                for request in served_requests:
                    rejection_reasons[request.vehicle_id] = "clearance_required"
            elif (
                current_phase_id
                and current_phase_id != "phase_clearance"
                and phase_id != current_phase_id
                and current_phase_age < minimum_hold_time
            ):
                feasible = False
                for request in served_requests:
                    rejection_reasons[request.vehicle_id] = "minimum_hold_time"
            for request in served_requests:
                if not request.downstream_available:
                    feasible = False
                    rejection_reasons[request.vehicle_id] = "downstream_blocked"
            for movement in movements:
                for occupied in occupied_movements:
                    if self._conflicts(movement, occupied):
                        feasible = False
                        occupied_zones.add(f"{movement}:{occupied}")
                        for request in served_requests:
                            if request.movement_id == movement:
                                rejection_reasons[request.vehicle_id] = "occupied_conflict_zone"
                for hdv in hdv_states:
                    hdv_movement = getattr(hdv, "movement_id", "")
                    hdv_id = getattr(hdv, "vehicle_id", "")
                    hdv_inside = bool(getattr(hdv, "inside_conflict_zone", False))
                    hdv_immediate = hdv_inside or getattr(hdv, "distance_to_conflict_zone", 999.0) <= 12.0
                    if hdv_movement and hdv_id and hdv_immediate:
                        if self._conflicts(movement, hdv_movement):
                            related_hdv_ids.add(hdv_id)
                            if (
                                hdv_inside and self.block_hdv_inside_conflicts
                            ) or (
                                not hdv_inside and self.block_hdv_immediate_conflicts
                            ):
                                feasible = False
                                for request in served_requests:
                                    if request.movement_id == movement:
                                        rejection_reasons[request.vehicle_id] = "hdv_immediate_conflict"
            rejected_ids = [
                request.vehicle_id
                for request in active_requests
                if request.vehicle_id not in requested_vehicle_ids or request.vehicle_id in rejection_reasons
            ]
            for request in active_requests:
                if request.vehicle_id not in requested_vehicle_ids and request.vehicle_id not in rejection_reasons:
                    if request.movement_id in request_movements:
                        rejection_reasons[request.vehicle_id] = "movement_not_in_phase"
            candidates.append(
                CandidatePhase(
                    phase_id=phase_id,
                    movement_ids=movements,
                    requested_vehicle_ids=requested_vehicle_ids,
                    rejected_vehicle_ids=tuple(sorted(set(rejected_ids))),
                    rejection_reasons=rejection_reasons,
                    related_hdv_ids=tuple(sorted(related_hdv_ids)),
                    occupied_conflict_zones=tuple(sorted(occupied_zones)),
                    downstream_status=downstream_status,
                    feasible=feasible,
                )
            )
        return sorted(candidates, key=lambda candidate: candidate.phase_id)

    def _conflicts(self, movement_a: str, movement_b: str) -> bool:
        if movement_a == movement_b:
            # Vehicles on the same movement form a longitudinal platoon. Rear-end
            # separation remains the vehicle safety gate/SUMO car-following job;
            # treating the leader as a phase conflict serializes the whole lane.
            return False
        return bool(self.conflict_matrix["matrix"][movement_a][movement_b].get("conflict"))
