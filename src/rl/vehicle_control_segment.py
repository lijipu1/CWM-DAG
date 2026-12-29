from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class SegmentEndReason(str, Enum):
    COMPLETED = "completed"
    COLLISION = "collision"
    SAFETY_TERMINATION = "safety_termination"
    GRANT_EXPIRED = "grant_expired"
    GRANT_REVOKED = "grant_revoked"
    TELEPORT = "teleport"
    EPISODE_END = "episode_end"


TERMINATED_REASONS = {
    SegmentEndReason.COMPLETED,
    SegmentEndReason.COLLISION,
    SegmentEndReason.SAFETY_TERMINATION,
}


@dataclass(frozen=True)
class VehicleControlSegment:
    scenario_id: str
    episode_id: str
    vehicle_id: str
    segment_id: str
    movement_id: str
    start_time: float
    end_time: float | None = None
    end_reason: SegmentEndReason | None = None
    entered_conflict_zone: bool = False
    transition_count: int = 0

    @property
    def terminated(self) -> bool:
        return self.end_reason in TERMINATED_REASONS

    @property
    def truncated(self) -> bool:
        return self.end_reason is not None and self.end_reason not in TERMINATED_REASONS

    def close(self, *, end_time: float, reason: SegmentEndReason, transition_count: int, entered_conflict_zone: bool) -> "VehicleControlSegment":
        if end_time < self.start_time:
            raise ValueError("Segment end_time cannot precede start_time.")
        return VehicleControlSegment(
            scenario_id=self.scenario_id,
            episode_id=self.episode_id,
            vehicle_id=self.vehicle_id,
            segment_id=self.segment_id,
            movement_id=self.movement_id,
            start_time=self.start_time,
            end_time=end_time,
            end_reason=reason,
            entered_conflict_zone=entered_conflict_zone,
            transition_count=transition_count,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "episode_id": self.episode_id,
            "vehicle_id": self.vehicle_id,
            "segment_id": self.segment_id,
            "movement_id": self.movement_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "end_reason": self.end_reason.value if self.end_reason else None,
            "entered_conflict_zone": self.entered_conflict_zone,
            "transition_count": self.transition_count,
            "terminated": self.terminated,
            "truncated": self.truncated,
        }


class SegmentIdFactory:
    def __init__(self) -> None:
        self._counts: dict[tuple[str, str], int] = {}

    def next_id(self, scenario_id: str, vehicle_id: str) -> str:
        key = (scenario_id, vehicle_id)
        self._counts[key] = self._counts.get(key, 0) + 1
        return f"{scenario_id}:{vehicle_id}:seg{self._counts[key]:03d}"
