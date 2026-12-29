from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


APPROACHES = {"E", "S", "W", "N"}
TURNS = {"L", "S", "R"}


@dataclass(frozen=True)
class ICVRequest:
    vehicle_id: str
    movement_id: str
    approach: str
    turn: str
    lane_id: str
    distance_to_stop_line: float
    speed: float
    request_time: float
    waiting_time: float
    estimated_arrival_time: float
    downstream_available: bool
    inside_conflict_zone: bool
    previous_grant_id: str | None = None
    acceleration: float = 0.0

    def __post_init__(self) -> None:
        _require_non_empty("vehicle_id", self.vehicle_id)
        _require_non_empty("movement_id", self.movement_id)
        _require_non_empty("lane_id", self.lane_id)
        if "_" not in self.movement_id:
            raise ValueError("movement_id must look like E_L, S_S, etc.")
        if self.approach not in APPROACHES:
            raise ValueError(f"Invalid approach: {self.approach}")
        if self.turn not in TURNS:
            raise ValueError(f"Invalid turn: {self.turn}")
        if self.movement_id[0] != self.approach or self.movement_id[2] != self.turn:
            raise ValueError("movement_id, approach and turn are inconsistent.")
        _require_non_negative("distance_to_stop_line", self.distance_to_stop_line)
        _require_non_negative("speed", self.speed)
        _require_non_negative("request_time", self.request_time)
        _require_non_negative("waiting_time", self.waiting_time)
        _require_non_negative("estimated_arrival_time", self.estimated_arrival_time)
        if not math.isfinite(float(self.acceleration)):
            raise ValueError("acceleration must be finite.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "movement_id": self.movement_id,
            "approach": self.approach,
            "turn": self.turn,
            "lane_id": self.lane_id,
            "distance_to_stop_line": self.distance_to_stop_line,
            "speed": self.speed,
            "request_time": self.request_time,
            "waiting_time": self.waiting_time,
            "estimated_arrival_time": self.estimated_arrival_time,
            "downstream_available": self.downstream_available,
            "inside_conflict_zone": self.inside_conflict_zone,
            "previous_grant_id": self.previous_grant_id,
            "acceleration": self.acceleration,
        }

    def service_age_at(self, simulation_time: float) -> float:
        """Return persistent roadside service debt for this request.

        SUMO's waiting time resets as soon as a stopped vehicle creeps.  That
        value is useful for physical delay metrics, but it cannot define
        roadside fairness because a 0.1 m/s movement would make an old request
        look new again.  Service age therefore starts at the first request in
        the control zone and remains monotonic until the vehicle enters.
        """

        value = float(simulation_time)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("simulation_time must be finite and non-negative.")
        if value + 1.0e-9 < float(self.request_time):
            raise ValueError("simulation_time precedes the ICV request time.")
        return value - float(self.request_time)


def _require_non_empty(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")


def _require_non_negative(name: str, value: float | int) -> None:
    if float(value) < 0:
        raise ValueError(f"{name} must be non-negative.")
