from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.conflict.movement_conflict_matrix import conflicting_movements
from src.rules.hdv_state import HDVState
from src.rules.rule_config import HDVRuleConfig


@dataclass(frozen=True)
class PriorityResult:
    must_yield: bool
    higher_priority_vehicles: tuple[HDVState, ...]
    reason: str


def resolve_priority(
    ego: HDVState,
    others: list[HDVState],
    conflict_matrix: dict[str, Any],
    config: HDVRuleConfig,
) -> PriorityResult:
    conflicting = [
        other
        for other in others
        if other.vehicle_id != ego.vehicle_id
        and other.movement_id in conflicting_movements(conflict_matrix, ego.movement_id)
    ]
    higher = [
        other
        for other in conflicting
        if _has_priority(other, ego, config)
        and other.distance_to_conflict_zone <= config.approach_detection_distance
    ]
    return PriorityResult(
        must_yield=bool(higher),
        higher_priority_vehicles=tuple(sorted(higher, key=lambda state: state.arrival_sequence)),
        reason="higher_priority_conflict_vehicle" if higher else "no_higher_priority_vehicle",
    )


def _has_priority(candidate: HDVState, ego: HDVState, config: HDVRuleConfig) -> bool:
    if candidate.emergency_priority != ego.emergency_priority:
        return candidate.emergency_priority
    if candidate.arrival_sequence != ego.arrival_sequence:
        return candidate.arrival_sequence < ego.arrival_sequence
    candidate_approach = config.approach_priority[candidate.approach]
    ego_approach = config.approach_priority[ego.approach]
    if candidate_approach != ego_approach:
        return candidate_approach > ego_approach
    candidate_turn = config.movement_priority[candidate.turn]
    ego_turn = config.movement_priority[ego.turn]
    if candidate_turn != ego_turn:
        return candidate_turn > ego_turn
    return candidate.vehicle_id < ego.vehicle_id
