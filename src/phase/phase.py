from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Phase:
    phase_id: str
    movement_ids: tuple[str, ...]
    conflict_free: bool
    involved_approaches: tuple[str, ...]
    involved_internal_lanes: tuple[str, ...]
    maximum_parallel_movements: int
    geometric_evidence: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.phase_id:
            raise ValueError("phase_id must not be empty.")
        if self.phase_id != "phase_clearance" and not self.movement_ids:
            raise ValueError("Only phase_clearance may have no movements.")
        if len(set(self.movement_ids)) != len(self.movement_ids):
            raise ValueError("movement_ids must be unique.")
        if self.maximum_parallel_movements != len(self.movement_ids):
            raise ValueError("maximum_parallel_movements must match movement count for this phase.")
        if not isinstance(self.geometric_evidence, dict):
            raise ValueError("geometric_evidence must be a dict.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_id": self.phase_id,
            "movement_ids": list(self.movement_ids),
            "conflict_free": self.conflict_free,
            "involved_approaches": list(self.involved_approaches),
            "involved_internal_lanes": list(self.involved_internal_lanes),
            "maximum_parallel_movements": self.maximum_parallel_movements,
            "geometric_evidence": self.geometric_evidence,
        }
