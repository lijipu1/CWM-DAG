from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.conflict.movement_conflict_matrix import conflicting_movements
from src.conflict.vehicle_conflict_mapper import vehicles_in_conflict_zone
from src.rules.hdv_state import HDVState
from src.rules.priority_resolver import resolve_priority
from src.rules.rule_config import HDVRuleConfig


VALID_ACTIONS = {"PROCEED", "YIELD", "STOP", "FOLLOW"}


@dataclass(frozen=True)
class HDVDecision:
    action: str
    reason_code: str
    conflicting_vehicle_ids: tuple[str, ...]
    conflicting_movements: tuple[str, ...]
    target_conflict_zones: tuple[str, ...]
    stop_required: bool
    rule_trace: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.action not in VALID_ACTIONS:
            raise ValueError(f"Invalid HDV action: {self.action}")
        if not self.reason_code:
            raise ValueError("reason_code must not be empty.")
        if not self.rule_trace:
            raise ValueError("rule_trace must not be empty.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reason_code": self.reason_code,
            "conflicting_vehicle_ids": list(self.conflicting_vehicle_ids),
            "conflicting_movements": list(self.conflicting_movements),
            "target_conflict_zones": list(self.target_conflict_zones),
            "stop_required": self.stop_required,
            "rule_trace": list(self.rule_trace),
        }


class HDVLawPolicy:
    def __init__(self, config: HDVRuleConfig, conflict_matrix: dict[str, Any]):
        self.config = config
        self.conflict_matrix = conflict_matrix

    def decide(self, ego: HDVState, others: list[HDVState]) -> HDVDecision:
        trace: list[str] = []
        conflict_movements = sorted(conflicting_movements(self.conflict_matrix, ego.movement_id))
        zones = tuple(_zones_for_movement(self.conflict_matrix, ego.movement_id))

        trace.append("check_inside_conflict_zone")
        if ego.inside_conflict_zone:
            return _decision(
                "PROCEED",
                "already_inside_conflict_zone",
                [],
                conflict_movements,
                zones,
                False,
                trace,
            )

        trace.append("check_leader_constraint")
        if ego.leader_id and ego.leader_gap is not None and ego.leader_gap <= self.config.leader_follow_gap:
            return _decision(
                "FOLLOW",
                "leader_constraint",
                [ego.leader_id],
                conflict_movements,
                zones,
                False,
                trace,
            )

        trace.append("check_downstream_available")
        if not ego.downstream_available:
            action = "STOP" if ego.distance_to_stop_line <= self.config.stop_line_buffer else "YIELD"
            return _decision(
                action,
                "downstream_blocked",
                [],
                conflict_movements,
                zones,
                True,
                trace,
            )

        trace.append("check_occupied_conflict_zone")
        occupied = vehicles_in_conflict_zone(ego, others, self.conflict_matrix)
        if occupied:
            action = "STOP" if ego.distance_to_stop_line <= self.config.stop_line_buffer else "YIELD"
            return _decision(
                action,
                "conflict_zone_occupied",
                [state.vehicle_id for state in occupied],
                [state.movement_id for state in occupied],
                zones,
                True,
                trace,
            )

        trace.append("check_priority")
        priority = resolve_priority(ego, others, self.conflict_matrix, self.config)
        if priority.must_yield:
            action = "STOP" if ego.distance_to_stop_line <= self.config.stop_line_buffer else "YIELD"
            return _decision(
                action,
                priority.reason,
                [state.vehicle_id for state in priority.higher_priority_vehicles],
                [state.movement_id for state in priority.higher_priority_vehicles],
                zones,
                True,
                trace,
            )

        trace.append("no_blocking_conflict")
        return _decision(
            "PROCEED",
            "no_blocking_conflict",
            [],
            conflict_movements,
            zones,
            False,
            trace,
        )


def _decision(
    action: str,
    reason: str,
    vehicle_ids: list[str],
    movements: list[str],
    zones: tuple[str, ...],
    stop_required: bool,
    trace: list[str],
) -> HDVDecision:
    return HDVDecision(
        action=action,
        reason_code=reason,
        conflicting_vehicle_ids=tuple(vehicle_ids),
        conflicting_movements=tuple(sorted(set(movements))),
        target_conflict_zones=zones,
        stop_required=stop_required,
        rule_trace=tuple(trace),
    )


def _zones_for_movement(conflict_matrix: dict[str, Any], movement_id: str) -> list[str]:
    zones = []
    for other, relation in conflict_matrix["matrix"][movement_id].items():
        if other == movement_id or not relation.get("conflict"):
            continue
        zones.append(f"{movement_id}:{other}")
    return zones
