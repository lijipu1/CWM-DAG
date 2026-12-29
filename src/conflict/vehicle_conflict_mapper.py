from __future__ import annotations

from typing import Any

from src.conflict.movement_conflict_matrix import conflicting_movements
from src.rules.hdv_state import HDVState


def conflicting_vehicle_ids(
    ego: HDVState,
    others: list[HDVState],
    conflict_matrix: dict[str, Any],
) -> list[str]:
    movements = conflicting_movements(conflict_matrix, ego.movement_id)
    return [
        other.vehicle_id
        for other in others
        if other.vehicle_id != ego.vehicle_id and other.movement_id in movements
    ]


def vehicles_in_conflict_zone(
    ego: HDVState,
    others: list[HDVState],
    conflict_matrix: dict[str, Any],
) -> list[HDVState]:
    movements = conflicting_movements(conflict_matrix, ego.movement_id)
    return [
        other
        for other in others
        if other.vehicle_id != ego.vehicle_id
        and other.movement_id in movements
        and other.inside_conflict_zone
    ]
