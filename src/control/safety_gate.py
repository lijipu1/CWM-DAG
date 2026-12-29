from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.phase.grant_manager import Grant
from src.phase.icv_request import ICVRequest


@dataclass(frozen=True)
class SafetyContext:
    leader_gap: float | None = None
    conflict_zone_occupied: bool = False
    conflicting_vehicle_ids: tuple[str, ...] = ()
    hdv_conflict_vehicle_ids: tuple[str, ...] = ()
    physical_hdv_conflict_vehicle_ids: tuple[str, ...] = ()
    hdv_precedence_vehicle_ids: tuple[str, ...] = ()
    physical_icv_conflict_vehicle_ids: tuple[str, ...] = ()
    conflict_zones: tuple[str, ...] = ()
    downstream_available: bool = True
    ttc: float | None = None
    pet: float | None = None
    speed_limit: float = 13.89
    acceleration: float = 0.0
    native_priority_open: bool | None = None
    exact_junction_foes_available: bool = False


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    failed_checks: tuple[str, ...]
    conflicting_vehicle_ids: tuple[str, ...]
    conflict_zones: tuple[str, ...]
    override_action: str | None
    decision_trace: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "failed_checks": list(self.failed_checks),
            "conflicting_vehicle_ids": list(self.conflicting_vehicle_ids),
            "conflict_zones": list(self.conflict_zones),
            "override_action": self.override_action,
            "decision_trace": list(self.decision_trace),
        }


@dataclass(frozen=True)
class SafetyGateConfig:
    minimum_leader_gap: float = 6.0
    minimum_ttc: float = 2.5
    minimum_pet: float = 1.5
    maximum_acceleration: float = 3.0
    maximum_deceleration: float = -6.0
    delegate_leader_gap_to_sumo: bool = False
    occupancy_requires_predicted_overlap: bool = False

    @classmethod
    def from_rule_config(cls, rule_config: dict[str, Any]) -> "SafetyGateConfig":
        safety = rule_config["safety"]
        integration = rule_config.get("integration", {})
        return cls(
            minimum_leader_gap=float(safety["minimum_leader_gap"]),
            minimum_ttc=float(safety["minimum_ttc"]),
            minimum_pet=float(safety["minimum_pet"]),
            maximum_acceleration=float(safety["maximum_acceleration"]),
            maximum_deceleration=float(safety["maximum_deceleration"]),
            delegate_leader_gap_to_sumo=bool(
                integration.get("sumo_native_longitudinal_safety", False)
            ),
            occupancy_requires_predicted_overlap=bool(
                integration.get("predictive_conflict_zone_release", False)
            ),
        )


class SafetyGate:
    def __init__(self, config: SafetyGateConfig | None = None):
        self.config = config or SafetyGateConfig()

    def evaluate(
        self,
        *,
        request: ICVRequest,
        grant: Grant | None,
        simulation_time: float,
        context: SafetyContext | None = None,
    ) -> SafetyDecision:
        context = context or SafetyContext(downstream_available=request.downstream_available)
        trace: list[str] = []
        failed: list[str] = []
        conflict_ids: set[str] = (
            set(context.conflicting_vehicle_ids)
            | set(context.hdv_conflict_vehicle_ids)
            | set(context.physical_hdv_conflict_vehicle_ids)
            | set(context.hdv_precedence_vehicle_ids)
            | set(context.physical_icv_conflict_vehicle_ids)
        )
        conflict_zones = set(context.conflict_zones)

        trace.append("check_inside_conflict_zone")
        if request.inside_conflict_zone:
            return SafetyDecision(
                allowed=True,
                failed_checks=(),
                conflicting_vehicle_ids=tuple(sorted(conflict_ids)),
                conflict_zones=tuple(sorted(conflict_zones)),
                override_action=None,
                decision_trace=tuple(trace + ["inside_conflict_zone_continue"]),
            )

        trace.append("check_grant_validity")
        if grant is None or not grant.valid_at(simulation_time):
            failed.append("grant_invalid")

        trace.append("check_leader_gap")
        if (
            not self.config.delegate_leader_gap_to_sumo
            and context.leader_gap is not None
            and context.leader_gap < self.config.minimum_leader_gap
        ):
            failed.append("leader_gap")

        trace.append("check_conflict_zone_occupancy")
        if context.conflict_zone_occupied and not (
            self.config.occupancy_requires_predicted_overlap
            and context.pet is not None
            and context.pet >= self.config.minimum_pet
        ):
            failed.append("conflict_zone_occupied")

        trace.append("check_hdv_rule_conflict")
        if context.hdv_conflict_vehicle_ids and not (
            self.config.occupancy_requires_predicted_overlap
            and context.pet is not None
            and context.pet >= self.config.minimum_pet
        ):
            failed.append("hdv_rule_conflict")

        trace.append("check_physical_hdv_conflict")
        exact_native_gap_is_safe = bool(
            context.exact_junction_foes_available
            and context.native_priority_open is True
            and (
                context.ttc is None
                or context.ttc >= self.config.minimum_ttc
            )
            and (
                context.pet is None
                or context.pet >= self.config.minimum_pet
            )
        )
        if (
            context.physical_hdv_conflict_vehicle_ids
            and not exact_native_gap_is_safe
        ):
            failed.append("physical_hdv_conflict")
        elif context.physical_hdv_conflict_vehicle_ids:
            trace.append("physical_hdv_conflict_cleared_by_exact_native_gap")

        trace.append("check_hdv_precedence")
        if context.hdv_precedence_vehicle_ids:
            # PET is unsigned. A positive value may mean that the HDV clears
            # first, so it cannot prove that direct ICV takeover is safe.
            failed.append("hdv_precedence")

        trace.append("check_physical_icv_conflict")
        if context.physical_icv_conflict_vehicle_ids:
            failed.append("physical_icv_conflict")

        trace.append("check_sumo_native_priority")
        if context.native_priority_open is False:
            trace.append("sumo_native_priority_delegated_at_execution")

        trace.append("check_downstream")
        if not context.downstream_available or not request.downstream_available:
            failed.append("downstream_blocked")

        trace.append("check_ttc")
        if context.ttc is not None and context.ttc < self.config.minimum_ttc:
            failed.append("ttc")

        trace.append("check_pet")
        if context.pet is not None and context.pet < self.config.minimum_pet:
            failed.append("pet")

        trace.append("check_physical_bounds")
        if request.speed > context.speed_limit:
            failed.append("speed_limit")
        if context.acceleration > self.config.maximum_acceleration:
            failed.append("acceleration")
        if context.acceleration < self.config.maximum_deceleration:
            failed.append("deceleration")

        return SafetyDecision(
            allowed=not failed,
            failed_checks=tuple(failed),
            conflicting_vehicle_ids=tuple(sorted(conflict_ids)),
            conflict_zones=tuple(sorted(conflict_zones)),
            override_action="SUMO_WAIT" if failed else None,
            decision_trace=tuple(trace),
        )
