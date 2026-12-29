from __future__ import annotations

from dataclasses import dataclass


APPROACHES = {"E", "S", "W", "N"}
TURNS = {"L", "S", "R"}


@dataclass(frozen=True)
class HDVState:
    vehicle_id: str
    movement_id: str
    approach: str
    turn: str
    edge_id: str
    lane_id: str
    speed: float
    acceleration: float
    distance_to_stop_line: float
    distance_to_conflict_zone: float
    inside_conflict_zone: bool
    leader_id: str | None
    leader_gap: float | None
    waiting_time: float
    arrival_sequence: int
    downstream_available: bool
    emergency_priority: bool = False

    def __post_init__(self) -> None:
        _require_non_empty("vehicle_id", self.vehicle_id)
        _require_non_empty("movement_id", self.movement_id)
        if "_" not in self.movement_id:
            raise ValueError("movement_id must look like E_L, S_S, etc.")
        if self.approach not in APPROACHES:
            raise ValueError(f"Invalid approach: {self.approach}")
        if self.turn not in TURNS:
            raise ValueError(f"Invalid turn: {self.turn}")
        if self.movement_id[0] != self.approach or self.movement_id[2] != self.turn:
            raise ValueError("movement_id, approach and turn are inconsistent.")
        _require_non_empty("edge_id", self.edge_id)
        _require_non_empty("lane_id", self.lane_id)
        _require_non_negative("speed", self.speed)
        _require_non_negative("waiting_time", self.waiting_time)
        _require_non_negative("arrival_sequence", self.arrival_sequence)
        if self.leader_gap is not None:
            _require_non_negative("leader_gap", self.leader_gap)


def _require_non_empty(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")


def _require_non_negative(name: str, value: float | int) -> None:
    if float(value) < 0:
        raise ValueError(f"{name} must be non-negative.")
