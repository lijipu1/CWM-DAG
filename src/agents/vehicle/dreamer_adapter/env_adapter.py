from __future__ import annotations

from dataclasses import dataclass, field

from .action_adapter import DreamerActionAdapter, DreamerActionDecision
from .observation_adapter import DreamerObservationAdapter


@dataclass
class VehicleDreamerEnvAdapter:
    observation_adapter: DreamerObservationAdapter = field(default_factory=DreamerObservationAdapter)
    action_adapter: DreamerActionAdapter = field(default_factory=DreamerActionAdapter)
    level1_passed: bool = False
    level2_passed: bool = False

    def reset(self) -> dict[str, object]:
        return {
            "adapter_ready": True,
            "observation_dim": self.observation_adapter.observation_dim,
            "level3_execution_allowed": self.level1_passed and self.level2_passed,
        }

    def get_action_mask(
        self,
        *,
        vehicle_type: str,
        grant_valid: bool,
        safety_allowed: bool = True,
        inside_conflict_zone: bool = False,
    ) -> DreamerActionDecision:
        return self.action_adapter.masks_for_vehicle(
            vehicle_type=vehicle_type,
            grant_valid=grant_valid,
            safety_allowed=safety_allowed,
            inside_conflict_zone=inside_conflict_zone,
        )

    def smoke_step(self) -> dict[str, object]:
        if not (self.level1_passed and self.level2_passed):
            return {
                "executed": False,
                "reason": "Level 1 JAX/GPU and Level 2 official Dreamer debug must pass before SUMO adapter smoke execution.",
            }
        return {"executed": True, "reason": "ready_for_level3_smoke"}
