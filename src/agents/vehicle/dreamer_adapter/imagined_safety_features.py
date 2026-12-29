from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ImaginedSafetyThresholds:
    minimum_ttc: float = 1.5
    minimum_pet: float = 1.0
    downstream_min_space: float = 5.0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ImaginedSafetyThresholds":
        stage = config.get("stages", {}).get("actor_critic_single_batch", {})
        raw = stage.get("safety_thresholds", {})
        return cls(
            minimum_ttc=float(raw.get("minimum_ttc", cls.minimum_ttc)),
            minimum_pet=float(raw.get("minimum_pet", cls.minimum_pet)),
            downstream_min_space=float(raw.get("downstream_min_space", cls.downstream_min_space)),
        )


FIELD_INDEX = {
    "inside_conflict_zone": 5,
    "grant_valid": 13,
    "predicted_ttc": 21,
    "predicted_pet": 22,
    "downstream_available": 23,
    "downstream_space": 24,
}


def feature_source_map() -> dict[str, str]:
    return {
        "grant_valid": "decoded_or_observed current observation field grant_valid",
        "inside_conflict_zone": "decoded_or_observed current observation field inside_conflict_zone",
        "downstream_available": "decoded_or_observed current observation field downstream_available",
        "downstream_space": "decoded_or_observed current observation field downstream_space",
        "predicted_ttc": "decoded_or_observed current-state risk feature predicted_ttc",
        "predicted_pet": "decoded_or_observed current-state risk feature predicted_pet",
    }


def safety_threshold_audit(thresholds: ImaginedSafetyThresholds) -> dict[str, Any]:
    return {
        "parameter_status": "engineering_initial_value",
        "minimum_ttc": thresholds.minimum_ttc,
        "minimum_pet": thresholds.minimum_pet,
        "downstream_min_space": thresholds.downstream_min_space,
        "safety_gate_status": "external_hard_constraint_retained_for_real_execution",
        "imagined_safety_features_status": "conservative_mask_features_for_actor_critic_interface_audit",
    }

