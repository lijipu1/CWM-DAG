from __future__ import annotations

from dataclasses import dataclass
from typing import Any


COMPONENT_NAMES = (
    "progress_reward",
    "conflict_zone_exit_reward",
    "route_completion_reward",
    "safe_enter_reward",
    "time_cost",
    "unnecessary_wait_penalty",
    "collision_penalty",
    "low_ttc_penalty",
    "low_pet_penalty",
    "downstream_block_penalty",
    "stopline_violation_penalty",
    "excessive_acceleration_penalty",
    "excessive_deceleration_penalty",
    "jerk_penalty",
    "action_switch_penalty",
)


DEFAULT_REWARD_WEIGHTS = {
    "progress_reward": 1.0,
    "conflict_zone_exit_reward": 5.0,
    "route_completion_reward": 10.0,
    "safe_enter_reward": 1.0,
    "time_cost": -0.01,
    "unnecessary_wait_penalty": -0.05,
    "collision_penalty": -100.0,
    "low_ttc_penalty": -5.0,
    "low_pet_penalty": -5.0,
    "downstream_block_penalty": -5.0,
    "stopline_violation_penalty": -50.0,
    "excessive_acceleration_penalty": -1.0,
    "excessive_deceleration_penalty": -1.0,
    "jerk_penalty": -0.1,
    "action_switch_penalty": -0.1,
}


@dataclass(frozen=True)
class RewardBreakdown:
    components: dict[str, float]

    def __post_init__(self) -> None:
        if set(self.components) != set(COMPONENT_NAMES):
            missing = sorted(set(COMPONENT_NAMES) - set(self.components))
            extra = sorted(set(self.components) - set(COMPONENT_NAMES))
            raise ValueError(f"Reward components mismatch. missing={missing} extra={extra}")

    @property
    def total_reward(self) -> float:
        return round(sum(float(value) for value in self.components.values()), 10)

    def to_dict(self) -> dict[str, Any]:
        return {name: float(self.components[name]) for name in COMPONENT_NAMES}

