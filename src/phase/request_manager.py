from __future__ import annotations

from dataclasses import dataclass, field

from src.phase.icv_request import ICVRequest


@dataclass
class RequestManager:
    requests: dict[str, ICVRequest] = field(default_factory=dict)
    removed_vehicle_ids: set[str] = field(default_factory=set)

    def reset(self) -> None:
        self.requests.clear()
        self.removed_vehicle_ids.clear()

    def submit(self, *, vehicle_type: str, request: ICVRequest) -> bool:
        if vehicle_type != "ICV":
            raise ValueError("Only ICV vehicles may submit right-of-way requests.")
        if request.inside_conflict_zone:
            return False
        if request.vehicle_id in self.removed_vehicle_ids:
            return False
        self.requests[request.vehicle_id] = request
        return True

    def remove_departed_or_passed(
        self,
        *,
        active_vehicle_ids: set[str],
        passed_target_vehicle_ids: set[str],
    ) -> None:
        for vehicle_id in list(self.requests):
            if vehicle_id not in active_vehicle_ids or vehicle_id in passed_target_vehicle_ids:
                self.requests.pop(vehicle_id, None)
                self.removed_vehicle_ids.add(vehicle_id)

    def remove_inside_conflict_zone(self, inside_vehicle_ids: set[str]) -> None:
        for vehicle_id in list(self.requests):
            if vehicle_id in inside_vehicle_ids:
                self.requests.pop(vehicle_id, None)
                self.removed_vehicle_ids.add(vehicle_id)

    def active_requests(self) -> list[ICVRequest]:
        return sorted(
            self.requests.values(),
            key=lambda request: (request.request_time, request.distance_to_stop_line, request.vehicle_id),
        )

    def get(self, vehicle_id: str) -> ICVRequest | None:
        return self.requests.get(vehicle_id)
