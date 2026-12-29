from __future__ import annotations

from typing import Any, Mapping


def is_coordination_conflict(
    conflict_matrix: Mapping[str, Mapping[str, Mapping[str, Any]]],
    left_movement: str,
    right_movement: str,
) -> bool:
    """Return conflicts that require roadside spatiotemporal coordination.

    Same-movement followers are governed by longitudinal car-following and the
    vehicle TTC gate. Treating them as intersection conflicts makes a platoon
    look unsafe merely because consecutive vehicles are close to one another.
    """

    if not left_movement or left_movement == right_movement:
        return False
    entry = conflict_matrix.get(left_movement, {}).get(right_movement, {})
    if not bool(entry.get("conflict", False)):
        return False
    conflict_types = {
        str(value) for value in entry.get("conflict_types", ())
    }
    return "same_movement" not in conflict_types
