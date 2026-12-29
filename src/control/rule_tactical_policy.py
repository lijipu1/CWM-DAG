from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.control.control_mode import TacticalAction
from src.control.safety_gate import SafetyContext
from src.phase.grant_manager import Grant
from src.phase.icv_request import ICVRequest


@dataclass(frozen=True)
class TacticalDecision:
    tactical_action: TacticalAction
    reason_code: str
    safety_checks: dict[str, bool]
    grant_remaining_time: float
    conflicting_vehicle_ids: tuple[str, ...]
    downstream_available: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "tactical_action": self.tactical_action.value,
            "reason_code": self.reason_code,
            "safety_checks": self.safety_checks,
            "grant_remaining_time": self.grant_remaining_time,
            "conflicting_vehicle_ids": list(self.conflicting_vehicle_ids),
            "downstream_available": self.downstream_available,
        }


class RuleTacticalPolicy:
    def __init__(
        self,
        *,
        minimum_grant_remaining_time: float = 0.5,
        minimum_leader_gap: float = 6.0,
        delegate_leader_gap_to_sumo: bool = False,
        predictive_conflict_zone_release: bool = False,
        minimum_pet: float = 1.5,
    ):
        self.minimum_grant_remaining_time = minimum_grant_remaining_time
        self.minimum_leader_gap = minimum_leader_gap
        self.delegate_leader_gap_to_sumo = delegate_leader_gap_to_sumo
        self.predictive_conflict_zone_release = predictive_conflict_zone_release
        self.minimum_pet = minimum_pet

    def decide(
        self,
        *,
        request: ICVRequest,
        grant: Grant | None,
        simulation_time: float,
        context: SafetyContext | None = None,
    ) -> TacticalDecision:
        context = context or SafetyContext(downstream_available=request.downstream_available)
        grant_remaining = 0.0
        predicted_conflict_clear = (
            self.predictive_conflict_zone_release
            and context.pet is not None
            and context.pet >= self.minimum_pet
        )
        checks = {
            "grant_valid": False,
            "not_inside_conflict_zone": not request.inside_conflict_zone,
            "conflict_clear": (
                not context.conflict_zone_occupied
                and not context.hdv_conflict_vehicle_ids
            )
            or predicted_conflict_clear,
            "leader_safe": self.delegate_leader_gap_to_sumo
            or context.leader_gap is None
            or context.leader_gap >= self.minimum_leader_gap,
            "downstream_available": request.downstream_available and context.downstream_available,
            "ttc_ok": context.ttc is None or context.ttc >= 2.5,
            "pet_ok": context.pet is None or context.pet >= self.minimum_pet,
        }
        if grant is not None:
            grant_remaining = max(0.0, grant.valid_until - simulation_time)
            checks["grant_valid"] = grant.valid_at(simulation_time)
        checks["grant_remaining"] = grant_remaining >= self.minimum_grant_remaining_time

        if all(checks.values()):
            return TacticalDecision(
                tactical_action=TacticalAction.ENTER,
                reason_code="all_enter_checks_passed",
                safety_checks=checks,
                grant_remaining_time=grant_remaining,
                conflicting_vehicle_ids=tuple(sorted(set(context.conflicting_vehicle_ids) | set(context.hdv_conflict_vehicle_ids))),
                downstream_available=checks["downstream_available"],
            )
        failed = [name for name, ok in checks.items() if not ok]
        return TacticalDecision(
            tactical_action=TacticalAction.WAIT,
            reason_code=";".join(failed),
            safety_checks=checks,
            grant_remaining_time=grant_remaining,
            conflicting_vehicle_ids=tuple(sorted(set(context.conflicting_vehicle_ids) | set(context.hdv_conflict_vehicle_ids))),
            downstream_available=checks["downstream_available"],
        )
