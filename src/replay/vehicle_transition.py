from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import json
import math


@dataclass(frozen=True)
class VehicleTransition:
    scenario_id: str
    episode_id: str
    vehicle_id: str
    segment_id: str
    timestep: float
    observation: dict[str, Any]
    grant_flag: bool
    tactical_action: str | None
    tactical_action_mask: tuple[int, int]
    motion_action: str | None
    motion_mask: tuple[int, int, int, int]
    safety_allowed: bool
    control_mode: str
    reward_components: dict[str, float]
    total_reward: float
    next_observation: dict[str, Any]
    terminated: bool
    truncated: bool
    vehicle_type: str = "ICV"
    movement_id: str = ""
    traffic_level: str = ""
    icv_penetration: float | None = None
    safety_denied: bool = False

    def __post_init__(self) -> None:
        if self.vehicle_type != "ICV":
            raise ValueError("Vehicle replay may only contain ICV samples.")
        if not self.grant_flag:
            raise ValueError("Vehicle replay may only contain authorized/granted ICV samples.")
        if self.tactical_action == "WAIT" and self.motion_action is not None:
            raise ValueError("WAIT replay samples must not contain a motion action.")
        if not any(self.motion_mask) and self.motion_action is not None:
            raise ValueError("motion_mask=0 samples must not contain a motion action.")
        if self.control_mode == "SUMO_WAIT" and self.motion_action is not None:
            raise ValueError("SUMO_WAIT samples must not encode SUMO acceleration as motion_action.")
        if self.terminated and self.truncated:
            raise ValueError("A transition cannot be both terminated and truncated.")
        total = round(sum(float(value) for value in self.reward_components.values()), 10)
        if not math.isclose(total, float(self.total_reward), rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"Reward components do not sum to total_reward: {total} != {self.total_reward}")

    def to_csv_row(self) -> dict[str, str]:
        return {
            "scenario_id": self.scenario_id,
            "episode_id": self.episode_id,
            "vehicle_id": self.vehicle_id,
            "segment_id": self.segment_id,
            "timestep": str(self.timestep),
            "observation": json.dumps(self.observation, separators=(",", ":"), sort_keys=True),
            "grant_flag": str(self.grant_flag),
            "tactical_action": self.tactical_action or "",
            "tactical_action_mask": json.dumps(list(self.tactical_action_mask)),
            "motion_action": self.motion_action or "",
            "motion_mask": json.dumps(list(self.motion_mask)),
            "safety_allowed": str(self.safety_allowed),
            "control_mode": self.control_mode,
            "reward_components": json.dumps(self.reward_components, separators=(",", ":"), sort_keys=True),
            "total_reward": str(self.total_reward),
            "next_observation": json.dumps(self.next_observation, separators=(",", ":"), sort_keys=True),
            "terminated": str(self.terminated),
            "truncated": str(self.truncated),
            "vehicle_type": self.vehicle_type,
            "movement_id": self.movement_id,
            "traffic_level": self.traffic_level,
            "icv_penetration": "" if self.icv_penetration is None else str(self.icv_penetration),
            "safety_denied": str(self.safety_denied),
        }

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> "VehicleTransition":
        return cls(
            scenario_id=row["scenario_id"],
            episode_id=row["episode_id"],
            vehicle_id=row["vehicle_id"],
            segment_id=row["segment_id"],
            timestep=float(row["timestep"]),
            observation=json.loads(row["observation"]),
            grant_flag=_as_bool(row["grant_flag"]),
            tactical_action=row["tactical_action"] or None,
            tactical_action_mask=tuple(json.loads(row["tactical_action_mask"])),  # type: ignore[arg-type]
            motion_action=row["motion_action"] or None,
            motion_mask=tuple(json.loads(row["motion_mask"])),  # type: ignore[arg-type]
            safety_allowed=_as_bool(row["safety_allowed"]),
            control_mode=row["control_mode"],
            reward_components={key: float(value) for key, value in json.loads(row["reward_components"]).items()},
            total_reward=float(row["total_reward"]),
            next_observation=json.loads(row["next_observation"]),
            terminated=_as_bool(row["terminated"]),
            truncated=_as_bool(row["truncated"]),
            vehicle_type=row.get("vehicle_type", "ICV"),
            movement_id=row.get("movement_id", ""),
            traffic_level=row.get("traffic_level", ""),
            icv_penetration=float(row["icv_penetration"]) if row.get("icv_penetration") else None,
            safety_denied=_as_bool(row.get("safety_denied", "False")),
        )


TRANSITION_CSV_FIELDS = tuple(VehicleTransition(
    scenario_id="s",
    episode_id="e",
    vehicle_id="v",
    segment_id="seg",
    timestep=0.0,
    observation={},
    grant_flag=True,
    tactical_action="WAIT",
    tactical_action_mask=(1, 1),
    motion_action=None,
    motion_mask=(0, 0, 0, 0),
    safety_allowed=False,
    control_mode="SUMO_WAIT",
    reward_components={"progress_reward": 0.0, "conflict_zone_exit_reward": 0.0, "route_completion_reward": 0.0, "safe_enter_reward": 0.0, "time_cost": 0.0, "unnecessary_wait_penalty": 0.0, "collision_penalty": 0.0, "low_ttc_penalty": 0.0, "low_pet_penalty": 0.0, "downstream_block_penalty": 0.0, "stopline_violation_penalty": 0.0, "excessive_acceleration_penalty": 0.0, "excessive_deceleration_penalty": 0.0, "jerk_penalty": 0.0, "action_switch_penalty": 0.0},
    total_reward=0.0,
    next_observation={},
    terminated=False,
    truncated=False,
).to_csv_row().keys())


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}

